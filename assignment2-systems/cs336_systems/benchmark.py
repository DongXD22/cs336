import argparse
from datetime import datetime, timezone
import csv
import json
import statistics
import subprocess
import sys
import timeit
from pathlib import Path
from uuid import uuid4
from contextlib import nullcontext


def summarize_timings(costs, tokens_per_step):
    """Summarize synchronized step durations in seconds, excluding warmup."""
    total = sum(costs)
    return {
        "total_s": total,
        "mean_ms": total * 1000 / len(costs),
        "std_ms": statistics.pstdev(costs) * 1000,
        "median_ms": statistics.median(costs) * 1000,
        "min_ms": min(costs) * 1000,
        "max_ms": max(costs) * 1000,
        "input_tokens_per_s": tokens_per_step * len(costs) / total,
    }


def append_summary(path, row):
    """每次实验追加一行，拒绝向列名不同的表中混写。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8", newline="") as stream:
        stream.seek(0)
        header = next(csv.reader(stream), None)
        if header is not None and header != list(row):
            raise ValueError(f"{path} 的 CSV 表头不匹配，请换一个输出文件")
        stream.seek(0, 2)
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if header is None:
            writer.writeheader()
        writer.writerow(row)


def load_queue(path):
    """相对路径从队列文件所在目录解析，启动实验前检查所有配置。"""
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("队列必须是非空 JSON 数组")
    jobs = []
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict) or set(entry) != {"model", "benchmark"}:
            raise ValueError(f"第 {index} 项必须且只能包含 model 和 benchmark")
        paths = []
        for key in ("model", "benchmark"):
            value = entry[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"第 {index} 项的 {key} 必须是非空路径")
            config = (path.parent / Path(value).expanduser()).resolve()
            try:
                data = json.loads(config.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("配置必须是 JSON 对象")
            except (OSError, ValueError) as exc:
                raise ValueError(f"第 {index} 项的 {key} 配置 {config} 无法读取：{exc}") from exc
            paths.append(str(config))
        jobs.append(paths)
    return jobs


def run_queue(args, jobs):
    """逐项启动独立进程，上一项退出并释放 GPU 资源后再继续。"""
    flags = []
    if args.csv:
        flags.extend(["--csv", str(args.csv)])
    if args.show_steps:
        flags.append("--show-steps")
    if args.json:
        flags.append("--json")
    results = []
    for index, (model, benchmark) in enumerate(jobs, 1):
        print(f"[{index}/{len(jobs)}] {model} | {benchmark}", file=sys.stderr, flush=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "-m", model, "-b", benchmark, *flags]
        process = subprocess.run(cmd, stdout=subprocess.PIPE if args.json else None, text=True)
        if process.returncode:
            raise SystemExit(f"队列第 {index} 项失败，退出码 {process.returncode}，后续实验已停止")
        if args.json:
            results.append(json.loads(process.stdout))
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', '--model', type=str)
    parser.add_argument('-b', '--benchmark', type=str)
    parser.add_argument('-q', '--queue', type=Path, help='按顺序执行 JSON 数组中指定的配置文件对')
    parser.add_argument('--json', action='store_true', help='以 JSON 输出结果及每步耗时')
    parser.add_argument('--csv', type=Path, metavar='PATH', help='将实验摘要和逐步耗时（秒）追加到 CSV 文件')
    parser.add_argument('--show-steps', action='store_true', help='在终端列出每步耗时（JSON 已包含）')
    args = parser.parse_args()
    if args.queue is not None:
        if args.model is not None or args.benchmark is not None:
            parser.error("--queue 不能与 --model 或 --benchmark 同时使用")
        try:
            jobs = load_queue(args.queue)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return run_queue(args, jobs)
    if not args.model or not args.benchmark:
        parser.error("单次运行需要 --model 和 --benchmark，批量运行请使用 --queue")

    from cs336_basics.model import BasicsTransformerLM
    from cs336_basics.nn_utils import cross_entropy
    from cs336_basics.optimizer import AdamW

    import torch

    model_config_path = args.model
    benchmark_config_path = args.benchmark
    with open(model_config_path, 'r', encoding='utf-8') as f:
        model_config = json.load(f)

    with open(benchmark_config_path, 'r', encoding='utf-8') as f:
        benchmark_config = json.load(f)

    model_params = model_config['model_params']
    adamw_params = model_config["adamw_params"]

    vocab_size: int = model_params['vocab_size']
    context_length: int = model_params['context_length']

    batch_size = benchmark_config['batch_size']
    warmup_steps = benchmark_config['warmup_steps']
    n_steps = benchmark_config["n_steps"]
    do_backward = benchmark_config["do_backward"]
    update_opt = benchmark_config["update_opt"] and do_backward
    autocast = benchmark_config.get("autocast", False)
    if not isinstance(autocast, bool):
        parser.error("autocast 必须是 JSON 布尔值 true 或 false")

    record_mem = benchmark_config.get("record_mem", False)
    if not isinstance(record_mem, bool):
        parser.error("record_mem 必须是 JSON 布尔值 true 或 false")
    snapshot_dir = benchmark_config.get("snapshot_dir", "results/memory")
    if record_mem:
        if not isinstance(snapshot_dir, str) or not snapshot_dir.strip():
            parser.error("snapshot_dir 必须是非空路径")
        snapshot_dir = Path(snapshot_dir).expanduser().resolve()
        snapshot_dir.mkdir(parents=True, exist_ok=True)

    if n_steps <= 0:
        parser.error("n_steps 必须大于 0")

    assert torch.cuda.is_available()

    device = torch.device('cuda:0')
    autocast_dtype = torch.bfloat16 if autocast else None
    precision_context = torch.autocast(device.type, dtype=autocast_dtype) if autocast else nullcontext()
    grad_context = nullcontext() if do_backward else torch.no_grad()
    model = BasicsTransformerLM(**model_params)
    model.to(device)
    opt = AdamW(model.parameters(), **adamw_params)

    x = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, context_length),
        device=device,
    )

    # 仅保留类型信息，避免跨迭代持有张量或计算图。
    logits_dtype = loss_dtype = None

    def step():
        nonlocal logits_dtype, loss_dtype
        loss_dtype = None
        with precision_context, grad_context:
            logits = model(x)
            logits_dtype = logits.dtype

            if do_backward:
                targets = x[:, 1:]
                loss: torch.Tensor = cross_entropy(logits[:, :-1], targets)
                loss_dtype = loss.dtype
        if do_backward:
            loss.backward()
            if update_opt:
                opt.step()
            opt.zero_grad()

    for _ in range(warmup_steps):
        step()
        torch.cuda.synchronize()

    if record_mem:
        torch.cuda.reset_peak_memory_stats()

    costs = []
    if record_mem:
        # 开始记录显存分配历史。
        torch.cuda.memory._record_memory_history(max_entries=1000000)
    torch.cuda.synchronize()

    for _ in range(n_steps):
        start = timeit.default_timer()
        step()
        torch.cuda.synchronize()
        end = timeit.default_timer()
        costs.append(end - start)

    peak_allocated_mib = peak_reserved_mib = snapshot_path = None
    if record_mem:
        peak_allocated_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024 ** 2)
        stage = "full" if update_opt else ("backward" if do_backward else "forward")
        precision = "bf16" if autocast else "fp32"
        snapshot_path = snapshot_dir / (
            f"{Path(model_config_path).stem}_ctx{context_length}_{stage}_{precision}_{uuid4().hex[:12]}.pickle"
        )
        torch.cuda.memory._dump_snapshot(str(snapshot_path))

    if record_mem:
        # 停止记录显存分配历史。
        torch.cuda.memory._record_memory_history(enabled=None)

    mode = "前向 + 损失" if loss_dtype is not None else "前向"
    if do_backward:
        mode += " + 反向"
    if update_opt:
        mode += " + AdamW 更新"
    gpu = torch.cuda.get_device_name(device)
    tokens_per_step = batch_size * context_length
    stats = summarize_timings(costs, tokens_per_step)
    metadata = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": Path(model_config_path).stem,
        "logits_dtype": str(logits_dtype),
        "loss_dtype": str(loss_dtype) if loss_dtype is not None else None,
        "model_config": model_config_path,
        "benchmark_config": benchmark_config_path,
        "gpu": gpu,
        "do_backward": do_backward,
        "update_opt": update_opt,
        "batch_size": batch_size,
        "context_length": context_length,
        "warmup_steps": warmup_steps,
        "n_steps": n_steps,
        "mode": mode,
        "record_mem": record_mem,
        "peak_allocated_mib": peak_allocated_mib,
        "peak_reserved_mib": peak_reserved_mib,
        "snapshot_path": str(snapshot_path) if snapshot_path is not None else None,
        "parameter_dtype": str(next(model.parameters()).dtype),
        "autocast": autocast,
        "autocast_dtype": str(autocast_dtype) if autocast else None,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
    }
    if args.csv:
        append_summary(args.csv, {
            **metadata,
            **{key: model_params.get(key) for key in (
                "vocab_size", "d_model", "d_ff", "num_layers", "num_heads", "rope_theta"
            )},
            "adamw_params": json.dumps(adamw_params, sort_keys=True) if update_opt else "",
            "step_times_s": json.dumps(costs),
            **stats,
        })
    if args.json:
        print(json.dumps({
            **metadata,
            "model_params": model_params,
            "adamw_params": adamw_params if update_opt else None,
            "summary": stats,
            "step_times_s": costs,
        }, ensure_ascii=False, indent=2))
        return

    print(f"""=== Transformer 性能测试 ===
完成时间    {metadata['completed_at_utc']}
模型配置    {metadata['model_name']} ({model_config_path})
测试配置    {benchmark_config_path}
模型结构    {model_params['num_layers']} 层，{model_params['num_heads']} 头，d_model={model_params['d_model']}，d_ff={model_params['d_ff']}
GPU         {gpu}
运行环境    PyTorch {metadata['torch_version']}，CUDA {metadata['cuda_version']}，参数类型 {metadata['parameter_dtype']}
自动混合精度  {metadata['autocast_dtype'] or '关闭'}
输出类型    logits {metadata['logits_dtype']}，loss {metadata['loss_dtype'] or '未计算'}
测试模式    {mode}
输入规模    批大小 {batch_size} × 序列长度 {context_length} = {tokens_per_step:,} tokens/步
测试步数    预热 {warmup_steps} 步，计时 {n_steps} 步

总耗时      {stats['total_s']:.6f} s（不含预热）
输入吞吐量  {stats['input_tokens_per_s']:,.2f} tokens/s

单步耗时（ms）
  平均值    {stats['mean_ms']:12.3f}
  总体标准差{stats['std_ms']:12.3f}
  中位数    {stats['median_ms']:12.3f}
  最小值    {stats['min_ms']:12.3f}
  最大值    {stats['max_ms']:12.3f}""")
    if record_mem:
        print(f"峰值显存    已分配 {peak_allocated_mib:.2f} MiB，已保留 {peak_reserved_mib:.2f} MiB")
        print(f"显存快照    {snapshot_path}")
    if args.show_steps:
        print("\n逐步耗时（ms，不含预热）")
        for index, seconds in enumerate(costs, 1):
            print(f"  第 {index:>3} 步  {seconds * 1000:12.3f}")


if __name__ == '__main__':
    main()
