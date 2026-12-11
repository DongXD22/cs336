"""在 Colab 上用 Google Drive 中的 token 文件训练或续训。"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ASSIGNMENT_DIR = Path(__file__).resolve().parents[1] / "assignment1-basics"
DRIVE_ROOT = Path("/content/drive/MyDrive/cs336/hw1")
TOKEN_PREFIXES = {"tinystories": "ts", "openwebtext": "owt"}


def run_training(
    preset: str = "tinystories",
    *,
    data_dir: Path = DRIVE_ROOT / "tokens",
    output_dir: Path | None = None,
    batch_size: int | None = None,
    max_steps: int | None = None,
) -> None:
    """将 token 文件复制到 Colab 本地磁盘，并把训练日志和检查点写入 Drive。"""
    import torch

    if preset not in TOKEN_PREFIXES:
        raise ValueError(f"未知训练配置 {preset!r}，请选择 tinystories 或 openwebtext")
    if not torch.cuda.is_available():
        raise RuntimeError("当前运行时没有可用的 CUDA GPU，请在 Colab 中选择 GPU")
    if not data_dir.is_dir():
        raise FileNotFoundError(f"未找到 {data_dir}，请先挂载 Google Drive 并准备 token 文件")

    config_path = ASSIGNMENT_DIR / "tests" / "configs" / f"{preset}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["device"] = "cuda:0"
    if batch_size is not None:
        config["batch_size"] = batch_size
    if max_steps is not None:
        config["max_steps"] = max_steps

    run_dir = output_dir if output_dir is not None else data_dir.parent / "runs" / preset
    log_path = run_dir / Path(config["log_path"]).name
    checkpoint_path = run_dir / Path(config["checkpoint_path"]).name
    config["log_path"] = str(log_path.resolve())
    config["checkpoint_path"] = str(checkpoint_path.resolve())
    if checkpoint_path.is_file():
        config["resume_from"] = str(checkpoint_path.resolve())

    local_data_dir = ASSIGNMENT_DIR / "data"
    local_data_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid"):
        filename = f"{TOKEN_PREFIXES[preset]}-{split}-ids.npy"
        source = data_dir / filename
        target = local_data_dir / filename
        source_stat = source.stat()
        if target.is_file():
            target_stat = target.stat()
            if (target_stat.st_size, target_stat.st_mtime_ns) == (source_stat.st_size, source_stat.st_mtime_ns):
                config[f"{split}_data"] = str(target)
                continue
        print(f"复制 {source} 到 {target}", flush=True)
        with TemporaryDirectory(dir=local_data_dir) as staging_dir:
            temporary_path = Path(staging_dir) / filename
            shutil.copy2(source, temporary_path)
            temporary_path.replace(target)
        config[f"{split}_data"] = str(target)

    with TemporaryDirectory() as directory:
        runtime_config = Path(directory) / f"{preset}-colab.json"
        runtime_config.write_text(json.dumps(config), encoding="utf-8")
        entry = "from pathlib import Path; import sys; from tests.train import main; main(Path(sys.argv[1]))"
        subprocess.run(
            [sys.executable, "-u", "-c", entry, str(runtime_config)],
            cwd=ASSIGNMENT_DIR,
            check=True,
        )


if __name__ == "__main__":
    run_training()
