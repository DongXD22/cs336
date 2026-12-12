"""在 Colab 笔记本中用 %run colab/run_queue.py 启动训练队列。"""

import json
import os
import subprocess
import sys
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

SCRIPT_DIR = Path(__file__).resolve().parent
ASSIGNMENT = SCRIPT_DIR.parent / "assignment1-basics"


def cache_tokens(source: Path, directory: Path) -> Path:
    """按来源区分同名文件，复制完成后再原子替换缓存。"""
    source_id = sha256(str(source.resolve()).encode()).hexdigest()[:16]
    target = directory / source_id / source.name
    metadata = source.stat()
    if target.is_file():
        cached = target.stat()
        if (cached.st_size, cached.st_mtime_ns) == (metadata.st_size, metadata.st_mtime_ns):
            return target
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"复制 {source} 到 {target}", flush=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        temporary = Path(staging) / source.name
        copy2(source, temporary)
        temporary.replace(target)
    return target


def launch_training(settings: dict) -> None:
    """准备数据和输出目录，在独立工作目录中启动标准训练脚本。"""
    root = Path(settings["drive_root"]).resolve()
    cache = Path(settings["token_cache_dir"]).resolve()
    env = os.environ.copy()
    env["CS336_QUEUE"] = str(ASSIGNMENT / settings["queue"])
    with TemporaryDirectory() as directory:
        work = Path(directory)
        for folder in ("logs", "checkpoints"):
            output = root / folder
            output.mkdir(exist_ok=True)
            (work / folder).symlink_to(output, target_is_directory=True)

        data = work / "data"
        data.mkdir()
        for source in (root / "tokens").iterdir():
            target = cache_tokens(source, cache) if source.name in settings["cache_files"] else source
            (data / source.name).symlink_to(target)

        subprocess.run([sys.executable, "-u", str(ASSIGNMENT / "tests/train.py")], cwd=work, env=env, check=True)


def main() -> None:
    settings = json.loads((SCRIPT_DIR / "config.json").read_text())
    if not isinstance(settings["release_colab_on_finish"], bool):
        raise ValueError("release_colab_on_finish 必须是 true 或 false")
    if not isinstance(settings["cache_files"], list):
        raise ValueError("cache_files 必须是文件名列表")
    drive = import_module("google.colab.drive")
    mount = Path(settings["mount_point"])
    if not (mount / "MyDrive").is_dir():
        drive.mount(str(mount))
    root = Path(settings["drive_root"])
    if not root.resolve().is_relative_to(mount.resolve()) or not (root / "tokens").is_dir():
        raise FileNotFoundError(f"请检查云盘路径 {root / 'tokens'}")
    launch_training(settings)
    if settings["release_colab_on_finish"]:
        print("全部任务已完成，正在同步云盘并释放运行时", flush=True)
        drive.flush_and_unmount(timeout_ms=120_000)
        import_module("google.colab.runtime").unassign()


if __name__ == "__main__":
    main()
