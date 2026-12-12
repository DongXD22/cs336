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


def _stage_tokens(data_dir: Path, token_prefix: str) -> dict[str, str]:
    local_data_dir = ASSIGNMENT_DIR / "data"
    local_data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split in ("train", "valid"):
        filename = f"{token_prefix}-{split}-ids.npy"
        source = data_dir / filename
        target = local_data_dir / filename
        paths[f"{split}_data"] = str(target)
        source_stat = source.stat()
        if target.is_file():
            target_stat = target.stat()
            if (target_stat.st_size, target_stat.st_mtime_ns) == (source_stat.st_size, source_stat.st_mtime_ns):
                continue
        print(f"复制 {source} 到 {target}", flush=True)
        with TemporaryDirectory(dir=local_data_dir) as staging_dir:
            temporary_path = Path(staging_dir) / filename
            shutil.copy2(source, temporary_path)
            temporary_path.replace(target)
    return paths


def run_training(
    preset: str | None = None,
    *other_presets: str,
    data_dir: Path = DRIVE_ROOT / "tokens",
    output_dir: Path | None = None,
    batch_size: int | None = None,
    max_steps: int | None = None,
    amp_dtype: str | None = None,
    compile_model: bool | None = None,
    release_colab_on_finish: bool | None = None,
) -> None:
    """复制 token 文件到本地磁盘，按顺序训练并把各次结果写入 Drive。"""
    import torch

    if preset is None:
        sys.path.insert(0, str(ASSIGNMENT_DIR))
        try:
            from training_queue import load_queue
        finally:
            sys.path.pop(0)
        names, release = load_queue(ASSIGNMENT_DIR / "tests" / "queue.json")
        presets = tuple(names)
        if release_colab_on_finish is None:
            release_colab_on_finish = release
    else:
        presets = (preset, *other_presets)
    if len(set(presets)) != len(presets):
        raise ValueError("串行训练的配置名称必须各不相同")
    sources = {
        path.stem: path
        for path in (ASSIGNMENT_DIR / "tests" / "configs").glob("*.json")
        if path.stem in TOKEN_PREFIXES or path.stem.startswith("ts_")
    }
    for name in presets:
        if name not in sources:
            raise ValueError(f"未知训练配置 {name!r}，可选配置为 {', '.join(sorted(sources))}")
    if not torch.cuda.is_available():
        raise RuntimeError("当前运行时没有可用的 CUDA GPU，请在 Colab 中选择 GPU")
    if not data_dir.is_dir():
        raise FileNotFoundError(f"未找到 {data_dir}，请先挂载 Google Drive 并准备 token 文件")

    overrides = {
        "batch_size": batch_size,
        "max_steps": max_steps,
        "amp_dtype": amp_dtype,
        "compile_model": compile_model,
        "release_colab_on_finish": release_colab_on_finish,
    }
    staged_tokens = {}
    with TemporaryDirectory() as directory:
        runtime_configs = []
        for name in presets:
            config = json.loads(sources[name].read_text(encoding="utf-8"))
            config["device"] = "cuda:0"
            config.update({key: value for key, value in overrides.items() if value is not None})
            if max_steps is not None and config.get("warmup_steps", 0) >= max_steps:
                config.pop("warmup_steps")

            run_dir = output_dir if output_dir is not None else data_dir.parent / "runs"
            if output_dir is None or len(presets) > 1:
                run_dir /= name
            log_path = run_dir / Path(config["log_path"]).name
            checkpoint_path = run_dir / Path(config["checkpoint_path"]).name
            config["log_path"] = str(log_path.resolve())
            config["checkpoint_path"] = str(checkpoint_path.resolve())
            if checkpoint_path.is_file():
                config["resume_from"] = str(checkpoint_path.resolve())

            token_prefix = TOKEN_PREFIXES.get(name, "ts")
            if token_prefix not in staged_tokens:
                staged_tokens[token_prefix] = _stage_tokens(data_dir, token_prefix)
            config.update(staged_tokens[token_prefix])

            runtime_config = Path(directory) / f"{name}-colab.json"
            runtime_config.write_text(json.dumps(config), encoding="utf-8")
            runtime_configs.append(str(runtime_config))

        entry = "from pathlib import Path; import sys; from tests.train import main; main(*map(Path, sys.argv[1:]))"
        subprocess.run(
            [sys.executable, "-u", "-c", entry, *runtime_configs],
            cwd=ASSIGNMENT_DIR,
            check=True,
        )


if __name__ == "__main__":
    run_training()
