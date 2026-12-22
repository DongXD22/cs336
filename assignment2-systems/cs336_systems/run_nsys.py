"""Serial Nsight Systems collection for benchmark.py (direct script entry point)."""

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

from benchmark import load_queue

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "nsys"
OPTIONS = [
    "--sample=none", "--cpuctxsw=none", "--trace=cuda,cublas,cudnn,osrt,nvtx",
    "--pytorch=functions-trace,autograd-shapes-nvtx",
]


def inspect_report(report, log):
    """Check the actual events, even when the profiler returned zero."""
    with tempfile.TemporaryDirectory(dir=report.parent) as folder:
        db = Path(folder) / "trace.sqlite"
        subprocess.run(
            ["nsys", "export", "--type=sqlite", "-o", str(db), str(report)],
            stdout=log, stderr=subprocess.STDOUT, check=True,
        )
        con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}

            def count(table):
                if table not in tables:
                    return 0
                return con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]

            return count("CUPTI_ACTIVITY_KIND_KERNEL"), count("NVTX_EVENTS")
        finally:
            con.close()


def collect(folder, model, benchmark, env, row, entry, options):
    folder.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix="run-", dir=folder))
    report = attempt / (folder.name + ".nsys-rep")
    log_path = attempt / "profile.log"
    summary = attempt / "timing.csv"
    row.update(log=str(log_path), report=str(report))
    cmd = [
        "nsys", "profile", *options, "-o", str(report.with_suffix("")),
        sys.executable, str(entry), "-m", model, "-b", benchmark,
        "--csv", str(summary), "--show-steps",
    ]
    with log_path.open("w", encoding="utf-8") as log:
        print(shlex.join(cmd), file=log, flush=True)
        result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or not summary.is_file() or not summary.stat().st_size:
            text = log_path.read_text(errors="replace").lower()
            return "OOM" if "out of memory" in text else "FAILED"
        if not report.is_file() or not report.stat().st_size:
            return "NO_REPORT"
        kernels, events = inspect_report(report, log)
        row.update(kernels=kernels, nvtx=events)
        if not kernels:
            return "NO_CUDA"
        return "OK" if events else "NO_NVTX"


def main():
    parser = argparse.ArgumentParser(description="串行采集 Nsight Systems 报告（默认 18 项）")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--xl-memory", action="store_true", help="XL 128 FP32 分层 NVTX 和 CUDA 显存采样，关闭缓存分配器")
    group.add_argument("-q", "--queue", type=Path, default=CONFIG / "queue.json")
    group.add_argument("--all-lengths", action="store_true", help="包含 2048 和 4096，共 30 项")
    parser.add_argument("-o", "--output", type=Path, default=Path("profiles"))
    parser.add_argument("--dry-run", action="store_true", help="仅校验并列出任务")
    parser.add_argument("--rerun", action="store_true", help="重新采集已完成项，保留历史报告")
    parser.add_argument("--fail-fast", action="store_true", help="首次失败后停止")
    args = parser.parse_args()
    queues = [] if args.xl_memory else [args.queue]
    if args.all_lengths:
        queues += [CONFIG / f"{m}_{n}.json" for m in ("small", "medium") for n in (2048, 4096)]
    try:
        jobs = [pair for q in queues for pair in load_queue(q)]
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    entry = HERE / "benchmark.py"
    options = OPTIONS
    if args.xl_memory:
        jobs = [(str(HERE / "experiments/models/xl_128.json"), str(CONFIG / "full_fp32_nvtx.json"))]
        entry = HERE.parent / "cs336-basics/profile_nvtx.py"
        options = [*OPTIONS, "--cuda-memory-usage=true"]
    names = [f"{Path(m).stem}_{Path(b).stem}" for m, b in jobs]
    if len(set(names)) != len(names):
        parser.error("任务名重复，请确保模型和测试配置文件名组合唯一")
    if args.dry_run:
        for i, name in enumerate(names, 1):
            print(f"[{i}/{len(jobs)}] {name}")
        return 0
    if not shutil.which("nsys"):
        parser.error("未找到 nsys，请先安装 Nsight Systems CLI")
    version = subprocess.check_output(["nsys", "--version"], text=True).strip()
    env = os.environ.copy()
    if args.xl_memory:
        env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE.parent / "cs336-basics"), env.get("PYTHONPATH")]))
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    fields = ["task", "status", "kernels", "nvtx", "elapsed_s", "report", "log"]
    failed = 0
    manifest = root / "history.csv"
    print(version, manifest, sep="\n", flush=True)
    with manifest.open("a+", encoding="utf-8", newline="") as stream:
        stream.seek(0)
        header = next(csv.reader(stream), None)
        if header is not None and header != fields:
            parser.error("history.csv 表头不匹配，请使用其他输出目录")
        stream.seek(0, 2)
        writer = csv.DictWriter(stream, fieldnames=fields)
        if header is None:
            writer.writeheader()
        for index, (name, (model, bench)) in enumerate(zip(names, jobs), 1):
            folder = root / name
            marker = folder / "success.json"
            config = {
                "model": json.loads(Path(model).read_text(encoding="utf-8")),
                "benchmark": json.loads(Path(bench).read_text(encoding="utf-8")),
                "profiler": version, "options": options,
            }
            print(f"[{index}/{len(jobs)}] {name}", flush=True)
            if not args.rerun and marker.exists():
                prev = json.loads(marker.read_text(encoding="utf-8"))
                old = folder / prev["report"]
                if prev["config"] == config and old.is_file() and old.stat().st_size == prev["size"]:
                    print("  SKIP", old, flush=True)
                    continue
            row = {"task": name}
            started = time.monotonic()
            try:
                status = collect(folder, model, bench, env, row, entry, options)
            except (subprocess.CalledProcessError, sqlite3.Error, OSError) as exc:
                print(exc, file=sys.stderr)
                status = "ERROR"
            if status == "OK":
                report = Path(row["report"])
                data = {"config": config, "report": str(report.relative_to(folder)), "size": report.stat().st_size}
                tmp = marker.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
                tmp.replace(marker)
            else:
                failed += 1
            row.update(status=status, elapsed_s=round(time.monotonic() - started, 2))
            writer.writerow(row)
            stream.flush()
            print(" ", status, row.get("report" if status == "OK" else "log", folder), flush=True)
            if status != "OK" and args.fail_fast:
                break
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
